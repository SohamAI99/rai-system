"""
tests/test_semantic_scholar.py — Unit + integration tests for
    app/services/semantic_scholar.py
    app/services/dedup.py

Test cases:
    1. test_successful_search        — valid JSON → correct PaperChunk list
    2. test_empty_results            — empty data array → empty list
    3. test_rate_limit_then_success  — 429 on first attempt, 200 on second
    4. test_timeout_returns_empty    — all retries timeout → empty list (no raise)
    5. test_missing_abstract_skipped — papers without abstract are filtered out
    6. test_citation_count_populated — citation_count field set from SS response

Deduplication tests:
    7. test_deduplicate_same_source       — removes exact duplicates within one list
    8. test_merge_arxiv_and_ss_overlap    — overlapping titles: arXiv wins, citation enriched
    9. test_merge_novel_ss_papers_added   — SS-only papers appended after arXiv papers
   10. test_normalise_punctuation_dedup   — punctuation differences still deduplicate

Run with: .venv/Scripts/pytest tests/test_semantic_scholar.py -v
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models import PaperChunk
from app.services.dedup import deduplicate, merge_results
from app.services.semantic_scholar import (
    MAX_RESULTS_CAP,
    search_semantic_scholar,
)


# ── Fixtures: sample SS API responses ─────────────────────────────────────────

def _make_ss_paper(
    paper_id: str = "abc123",
    title: str = "Attention Is All You Need",
    abstract: str = "We propose a new network architecture based on attention.",
    authors: list | None = None,
    year: int = 2017,
    citation_count: int = 50000,
    url: str = "https://www.semanticscholar.org/paper/abc123",
) -> dict:
    """Build a minimal Semantic Scholar paper dict."""
    return {
        "paperId": paper_id,
        "title": title,
        "abstract": abstract,
        "authors": [{"name": n} for n in (authors or ["Ashish Vaswani"])],
        "year": year,
        "citationCount": citation_count,
        "externalIds": {},
        "url": url,
    }


def _make_mock_response(data: list, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json = MagicMock(return_value={"data": data, "total": len(data)})
    resp.headers = {}
    resp.raise_for_status = MagicMock()
    return resp


def _make_mock_429(retry_after: str | None = "5") -> MagicMock:
    resp = MagicMock()
    resp.status_code = 429
    resp.headers = {"Retry-After": retry_after} if retry_after else {}
    resp.raise_for_status = MagicMock()
    return resp


def _make_paper_chunk(
    paper_id: str = "arxiv001",
    title: str = "Attention Is All You Need",
    source: str = "arxiv",
    year: int = 2017,
    citation_count: int | None = None,
) -> PaperChunk:
    return PaperChunk(
        paper_id=paper_id,
        title=title,
        authors=["Test Author"],
        year=year,
        abstract="Test abstract.",
        chunk_text="Test abstract.",
        source=source,
        url=f"https://arxiv.org/abs/{paper_id}",
        citation_count=citation_count,
    )


# ── Test 1: Successful search ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_successful_search():
    """
    GIVEN a valid SS JSON response with 2 papers
    WHEN  search_semantic_scholar() is called
    THEN  it returns a list of 2 correct PaperChunks.
    """
    papers = [
        _make_ss_paper("id1", "Transformer Survey", "A survey of transformer models.", year=2022, citation_count=1200),
        _make_ss_paper("id2", "BERT Pretraining", "We introduce BERT.", year=2019, citation_count=45000),
    ]
    mock_response = _make_mock_response(papers)

    with patch("app.services.semantic_scholar.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_semantic_scholar("transformer models", max_results=5)

    assert len(results) == 2
    assert results[0].source == "semantic_scholar"
    assert results[0].paper_id == "id1"
    assert results[0].citation_count == 1200
    assert results[1].citation_count == 45000
    assert results[0].chunk_index == 0
    assert results[0].chunk_text == results[0].abstract


# ── Test 2: Empty results ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_empty_results():
    """
    GIVEN an SS response with an empty data array
    WHEN  search_semantic_scholar() is called
    THEN  it returns an empty list without raising.
    """
    mock_response = _make_mock_response([])

    with patch("app.services.semantic_scholar.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_semantic_scholar("xyzzy_nonexistent_12345", max_results=5)

    assert results == []


# ── Test 3: Rate limit (429) then success ──────────────────────────────────────

@pytest.mark.asyncio
async def test_rate_limit_then_success():
    """
    GIVEN first request returns 429 with Retry-After: 5
    WHEN  search_semantic_scholar() is called
    THEN  it sleeps the correct duration and succeeds on the second attempt.
    """
    papers = [_make_ss_paper()]
    mock_429 = _make_mock_429(retry_after="5")
    mock_200 = _make_mock_response(papers)

    with patch("app.services.semantic_scholar.httpx.AsyncClient") as MockClient, \
         patch("app.services.semantic_scholar.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[mock_429, mock_200])
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_semantic_scholar("attention mechanisms", max_results=3)

    assert len(results) == 1
    assert results[0].paper_id == "abc123"
    # Verify sleep was called with 5 s from Retry-After header
    mock_sleep.assert_any_call(5)


# ── Test 4: All retries timeout → empty list ───────────────────────────────────

@pytest.mark.asyncio
async def test_timeout_returns_empty():
    """
    GIVEN every SS request raises TimeoutException
    WHEN  search_semantic_scholar() exhausts 3 retries
    THEN  it returns an empty list without raising.
    """
    import httpx as real_httpx

    with patch("app.services.semantic_scholar.httpx.AsyncClient") as MockClient, \
         patch("app.services.semantic_scholar.asyncio.sleep", new_callable=AsyncMock):

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=real_httpx.TimeoutException("Request timed out")
        )
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_semantic_scholar("deep learning", max_results=5)

    assert results == []
    assert mock_client.get.call_count == 3


# ── Test 5: Papers missing abstract are filtered ───────────────────────────────

@pytest.mark.asyncio
async def test_missing_abstract_skipped():
    """
    GIVEN one paper has no abstract and one has a valid abstract
    WHEN  search_semantic_scholar() is called
    THEN  only the paper with an abstract is returned.
    """
    papers = [
        _make_ss_paper("id1", "Good Paper", "A great abstract.", citation_count=100),
        {**_make_ss_paper("id2", "Bad Paper", citation_count=50), "abstract": None},
    ]
    mock_response = _make_mock_response(papers)

    with patch("app.services.semantic_scholar.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_semantic_scholar("test query", max_results=5)

    assert len(results) == 1
    assert results[0].paper_id == "id1"


# ── Test 6: citation_count correctly populated ────────────────────────────────

@pytest.mark.asyncio
async def test_citation_count_populated():
    """
    GIVEN an SS paper with citationCount=9999
    WHEN  converted to PaperChunk
    THEN  citation_count is exactly 9999.
    """
    papers = [_make_ss_paper(citation_count=9999)]
    mock_response = _make_mock_response(papers)

    with patch("app.services.semantic_scholar.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_semantic_scholar("test", max_results=1)

    assert results[0].citation_count == 9999


# ── Deduplication tests ────────────────────────────────────────────────────────

def test_deduplicate_same_source():
    """
    GIVEN a list with two identical-title arXiv papers
    WHEN  deduplicate() is called
    THEN  only the first copy is kept.
    """
    papers = [
        _make_paper_chunk("id1", "Attention Is All You Need", "arxiv"),
        _make_paper_chunk("id2", "Attention Is All You Need", "arxiv"),
        _make_paper_chunk("id3", "BERT Pretraining", "arxiv"),
    ]
    result = deduplicate(papers)
    assert len(result) == 2
    assert result[0].paper_id == "id1"
    assert result[1].paper_id == "id3"


def test_merge_arxiv_and_ss_overlap():
    """
    GIVEN arXiv and SS both return the same paper
    WHEN  merge_results() is called
    THEN  only one copy exists (arXiv source kept), enriched with SS citation_count.
    """
    arxiv_papers = [_make_paper_chunk("arxiv001", "Attention Is All You Need", "arxiv", citation_count=None)]
    ss_papers = [_make_paper_chunk("ss001", "Attention Is All You Need", "semantic_scholar", citation_count=55000)]

    merged = merge_results(arxiv_papers, ss_papers)

    assert len(merged) == 1
    assert merged[0].source == "arxiv"
    assert merged[0].citation_count == 55000  # enriched from SS


def test_merge_novel_ss_papers_added():
    """
    GIVEN SS returns a paper not found in arXiv results
    WHEN  merge_results() is called
    THEN  the novel SS paper is appended after all arXiv papers.
    """
    arxiv_papers = [_make_paper_chunk("ax1", "Transformer Model", "arxiv")]
    ss_papers = [
        _make_paper_chunk("ss1", "Transformer Model", "semantic_scholar"),   # duplicate
        _make_paper_chunk("ss2", "Unique SS Paper Only", "semantic_scholar"),  # novel
    ]

    merged = merge_results(arxiv_papers, ss_papers)

    assert len(merged) == 2
    titles = [p.title for p in merged]
    assert "Transformer Model" in titles
    assert "Unique SS Paper Only" in titles
    # arXiv paper first
    assert merged[0].source == "arxiv"


def test_normalise_punctuation_dedup():
    """
    GIVEN two papers whose titles differ only by punctuation
    WHEN  merge_results() is called
    THEN  they are treated as duplicates and merged into one.
    """
    arxiv_papers = [_make_paper_chunk("ax1", "BERT: Pre-training Deep Transformers", "arxiv")]
    ss_papers = [_make_paper_chunk("ss1", "BERT Pre training Deep Transformers", "semantic_scholar", citation_count=100)]

    merged = merge_results(arxiv_papers, ss_papers)

    assert len(merged) == 1
    assert merged[0].source == "arxiv"
    assert merged[0].citation_count == 100
