"""
app/rag/reranker.py — Cross-encoder reranking.
Model: cross-encoder/ms-marco-MiniLM-L-6-v2
Gracefully falls back to returning input unchanged if model unavailable.
"""
from typing import List
from app.models import VectorResult
from app.utils.logger import get_logger

logger = get_logger(__name__)
_cross_encoder = None
_load_attempted = False


def _get_cross_encoder():
    """Lazy-load the CrossEncoder model. Returns None if unavailable."""
    global _cross_encoder, _load_attempted
    if _load_attempted:
        return _cross_encoder
    _load_attempted = True
    try:
        from sentence_transformers import CrossEncoder  # type: ignore

        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("Cross-encoder model loaded successfully.")
    except Exception as exc:
        logger.warning(
            "Could not load cross-encoder model: %s. Reranking disabled.", exc
        )
        _cross_encoder = None
    return _cross_encoder


def rerank(
    query: str,
    results: List[VectorResult],
    top_k: int = 5,
) -> List[VectorResult]:
    """
    Rerank results using a cross-encoder model.

    Takes the top max(top_k*2, 10) candidates from results, scores each
    (query, chunk_text) pair, and returns the top_k highest-scoring items.

    Falls back to score-sorted input if the model is unavailable or fails.
    """
    if not results:
        return []

    # Use a broader candidate set so the cross-encoder has more to work with
    candidates = results[: max(top_k * 2, 10)]

    encoder = _get_cross_encoder()
    if encoder is None:
        logger.debug("Reranker unavailable, returning top_%d by score.", top_k)
        return sorted(results, key=lambda r: r.score, reverse=True)[:top_k]

    try:
        pairs = [(query, r.chunk_text) for r in candidates]
        scores = encoder.predict(pairs)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        reranked = [r for _, r in ranked[:top_k]]
        logger.info("Reranked %d results to top %d.", len(candidates), top_k)
        return reranked
    except Exception as exc:
        logger.warning("Reranking failed: %s. Returning by score.", exc)
        return sorted(results, key=lambda r: r.score, reverse=True)[:top_k]
