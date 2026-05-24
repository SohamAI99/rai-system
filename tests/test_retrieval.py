"""
tests/test_retrieval.py — Unit tests for hybrid retrieval and reranker.

Tests:
1. test_hybrid_retrieve_with_papers   — semantic + BM25 combined result
2. test_hybrid_retrieve_qdrant_unavailable — falls back to BM25-only
3. test_reranker_fallback_no_model    — reranker returns sorted-by-score when model absent
"""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from app.models import PaperChunk, VectorResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _paper(pid: str, title: str, abstract: str) -> PaperChunk:
    return PaperChunk(
        paper_id=pid, title=title, authors=["Author"],
        year=2023, abstract=abstract, chunk_text=abstract,
        source="arxiv", url=f"https://arxiv.org/abs/{pid}", citation_count=None,
    )


def _vresult(pid: str, title: str, score: float) -> VectorResult:
    return VectorResult(
        paper_id=pid, title=title, score=score,
        abstract="abstract text", chunk_text="abstract text",
        source="arxiv", url=f"https://arxiv.org/abs/{pid}",
        year=2023, citation_count=None,
    )


# ── Test 1: Hybrid retrieve with semantic results available ───────────────────

@pytest.mark.asyncio
async def test_hybrid_retrieve_with_papers():
    """
    GIVEN Qdrant returns one semantic result and BM25 scores two papers
    WHEN  hybrid_retrieve is called
    THEN  returns a combined ranked list (at least 1 result).
    """
    from app.rag.retrieval import hybrid_retrieve

    papers = [
        _paper("p1", "Attention mechanisms in NLP", "We study attention in transformers."),
        _paper("p2", "BERT language model", "BERT is a bidirectional encoder."),
    ]
    mock_semantic = [_vresult("p1", "Attention mechanisms in NLP", 0.92)]

    with patch("app.rag.retrieval.qdrant_service") as mock_svc:
        mock_svc.search = AsyncMock(return_value=mock_semantic)
        results = await hybrid_retrieve("transformer attention", papers, top_k=5)

    assert isinstance(results, list)
    assert len(results) >= 1
    # Top result should be p1 (highest semantic score)
    assert results[0].paper_id == "p1"


# ── Test 2: Qdrant unavailable → BM25-only fallback ──────────────────────────

@pytest.mark.asyncio
async def test_hybrid_retrieve_qdrant_unavailable():
    """
    GIVEN Qdrant returns an empty list (unreachable)
    WHEN  hybrid_retrieve is called with papers
    THEN  returns BM25-only fallback results (non-empty if any paper matches).
    """
    from app.rag.retrieval import hybrid_retrieve

    papers = [
        _paper("p1", "Attention is all you need", "Transformer architecture paper."),
    ]

    with patch("app.rag.retrieval.qdrant_service") as mock_svc:
        mock_svc.search = AsyncMock(return_value=[])
        results = await hybrid_retrieve("transformer", papers, top_k=5)

    assert isinstance(results, list)
    # BM25 fallback should return at least the one paper
    assert len(results) >= 1


# ── Test 3: Reranker falls back when model not loaded ────────────────────────

def test_reranker_fallback_no_model():
    """
    GIVEN the cross-encoder model cannot be loaded
    WHEN  rerank() is called
    THEN  returns top_k results sorted by descending score (no exception raised).
    """
    from app.rag.reranker import rerank

    results = [
        _vresult("p1", "Paper High Score", 0.95),
        _vresult("p2", "Paper Mid Score", 0.70),
        _vresult("p3", "Paper Low Score", 0.50),
    ]

    with patch("app.rag.reranker._get_cross_encoder", return_value=None):
        reranked = rerank("transformer attention", results, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].score >= reranked[1].score  # still sorted descending
    assert reranked[0].paper_id == "p1"            # highest score first
