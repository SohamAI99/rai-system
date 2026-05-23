"""
app/rag/reranker.py — Cross-encoder reranking using ms-marco-MiniLM-L-6-v2.

Public interface:
    rerank(query, results, top_k)       → List[VectorResult]   (sync)
    rerank_async(query, results, top_k) → List[VectorResult]   (async wrapper)

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
    ~22MB, runs on CPU, ~50ms per (query, passage) pair.

The cross-encoder is loaded lazily on first call and cached in module scope.
Subsequent calls reuse the same model instance (no re-download).

The reranker overwrites result.rerank_score so VectorResult.score
automatically returns the best available score.
"""

import asyncio
from typing import List, Optional

from app.models import VectorResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Module-level model cache (lazy-loaded)
_cross_encoder = None


def _get_cross_encoder():
    """
    Lazily load and cache the CrossEncoder model.

    Import is deferred so the module can be imported even if
    sentence-transformers is not installed (tests can mock this function).
    """
    global _cross_encoder
    if _cross_encoder is None:
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading CrossEncoder model: %s", RERANK_MODEL)
            _cross_encoder = CrossEncoder(RERANK_MODEL)
            logger.info("CrossEncoder model loaded.")
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for reranking. "
                "Install it with: pip install sentence-transformers"
            ) from exc
    return _cross_encoder


def rerank(
    query: str,
    results: List[VectorResult],
    top_k: int = 5,
) -> List[VectorResult]:
    """
    Rerank *results* using a cross-encoder model.

    Args:
        query:   Original user query string.
        results: VectorResult list from hybrid retrieval (pre-sorted by hybrid_score).
        top_k:   Number of results to return after reranking.

    Returns:
        Top *top_k* results sorted by cross-encoder score (highest first).
        If the model fails, returns the original results sliced to top_k.
    """
    if not results:
        return []

    if len(results) <= 1:
        return results[:top_k]

    try:
        encoder = _get_cross_encoder()
        pairs = [(query, r.chunk_text or r.abstract) for r in results]
        scores: List[float] = encoder.predict(pairs).tolist()

        for result, score in zip(results, scores):
            result.rerank_score = float(score)

        reranked = sorted(results, key=lambda r: r.rerank_score or 0.0, reverse=True)
        final = reranked[:top_k]

        logger.info(
            "Reranker → top %d | rerank_scores: %s",
            len(final),
            [round(r.rerank_score or 0, 3) for r in final],
        )
        return final

    except Exception as exc:
        logger.error(
            "Reranker failed — returning hybrid-ranked results: %s", exc
        )
        return sorted(results, key=lambda r: r.hybrid_score, reverse=True)[:top_k]


async def rerank_async(
    query: str,
    results: List[VectorResult],
    top_k: int = 5,
) -> List[VectorResult]:
    """
    Async wrapper for rerank() — runs in a thread executor so it doesn't
    block the FastAPI event loop during CPU-bound inference.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, rerank, query, results, top_k)
