"""
app/rag/embeddings.py — Embedding generation using OpenAI text-embedding-3-small.

Public interface:
    generate_embedding(text)            → List[float]  (1536 dims)
    generate_embeddings_batch(texts)    → List[List[float]]

Uses a module-level AsyncOpenAI client to avoid re-initialising on every call.
Token limit: text-embedding-3-small accepts up to 8191 tokens; long texts are
truncated via tiktoken before sending.
"""

from functools import lru_cache
from typing import List

from openai import AsyncOpenAI

from app.config import settings
from app.utils.logger import get_logger
from app.utils.text_utils import count_tokens, _ENCODER

logger = get_logger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMS = 1536
MAX_EMBEDDING_TOKENS = 8000   # safe limit below the 8191 model max


@lru_cache(maxsize=1)
def _get_client() -> AsyncOpenAI:
    """Return a cached AsyncOpenAI client."""
    return AsyncOpenAI(api_key=settings.openai_api_key)


def _truncate_for_embedding(text: str) -> str:
    """
    Truncate *text* to MAX_EMBEDDING_TOKENS tokens.

    text-embedding-3-small silently truncates anyway, but doing it
    explicitly ensures we never waste tokens on trailing whitespace/boilerplate.
    """
    tokens = _ENCODER.encode(text)
    if len(tokens) <= MAX_EMBEDDING_TOKENS:
        return text
    truncated_tokens = tokens[:MAX_EMBEDDING_TOKENS]
    truncated = _ENCODER.decode(truncated_tokens)
    logger.debug(
        "Truncated text from %d → %d tokens for embedding.",
        len(tokens), MAX_EMBEDDING_TOKENS,
    )
    return truncated


async def generate_embedding(text: str) -> List[float]:
    """
    Generate a 1536-dimensional embedding vector for *text*.

    Args:
        text: Any string (abstract, chunk, query, etc.)

    Returns:
        List[float] of length 1536.

    Raises:
        openai.APIError on API failure — callers should handle or let bubble
        to the agent error handler.
    """
    if not text.strip():
        logger.warning("generate_embedding called with empty text — returning zero vector.")
        return [0.0] * EMBEDDING_DIMS

    safe_text = _truncate_for_embedding(text)
    client = _get_client()

    response = await client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=safe_text,
    )
    vector = response.data[0].embedding
    logger.debug("Generated embedding | dims=%d tokens≈%d", len(vector), count_tokens(safe_text))
    return vector


async def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a list of texts in a single API call.

    Batching is more efficient than N individual calls for bulk ingestion.

    Args:
        texts: List of strings (e.g. paper chunk_texts).

    Returns:
        List of embedding vectors in the same order as input texts.
    """
    if not texts:
        return []

    safe_texts = [_truncate_for_embedding(t) if t.strip() else " " for t in texts]
    client = _get_client()

    response = await client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=safe_texts,
    )

    # API guarantees order matches input
    vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    logger.info("Batch embedding complete | count=%d", len(vectors))
    return vectors
