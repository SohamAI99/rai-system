"""
app/rag/embeddings.py — OpenAI embedding generation.
Model: text-embedding-3-small (1536 dimensions) as per TRD §2.3.
"""
import tiktoken
from typing import List
from openai import AsyncOpenAI
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
_client: AsyncOpenAI | None = None
_ENCODER = tiktoken.get_encoding("cl100k_base")
EMBEDDING_MODEL = "text-embedding-3-small"
MAX_TOKENS = 8000


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


def _truncate(text: str) -> str:
    """Truncate text to MAX_TOKENS tokens using cl100k_base encoding."""
    tokens = _ENCODER.encode(text)
    if len(tokens) > MAX_TOKENS:
        tokens = tokens[:MAX_TOKENS]
        text = _ENCODER.decode(tokens)
    return text


async def generate_embedding(text: str) -> List[float]:
    """Generate a single embedding vector for text. Returns list of 1536 floats."""
    try:
        text = _truncate(text.replace("\n", " "))
        client = _get_client()
        resp = await client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
        return resp.data[0].embedding
    except Exception as exc:
        logger.error("Embedding generation failed: %s", exc)
        return [0.0] * 1536


async def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for multiple texts. Returns list of embedding vectors."""
    results = []
    for text in texts:
        emb = await generate_embedding(text)
        results.append(emb)
    return results
