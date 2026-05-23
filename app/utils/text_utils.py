"""
app/utils/text_utils.py — Text chunking and cleaning helpers.

Shared by both the RAG ingestion pipeline (PDF) and the arXiv/SS services.
Token counting uses tiktoken with the cl100k_base encoding (same model family
as text-embedding-3-small and GPT-4o).
"""

import re
import unicodedata
from typing import Generator

import tiktoken

# Shared encoder — cl100k_base covers GPT-4o, text-embedding-3-small
_ENCODER = tiktoken.get_encoding("cl100k_base")

# Defaults from TRD §5.1
DEFAULT_CHUNK_SIZE = 512    # tokens
DEFAULT_CHUNK_OVERLAP = 50  # tokens


def count_tokens(text: str) -> int:
    """Return the number of tokens in *text* using cl100k_base."""
    return len(_ENCODER.encode(text))


def clean_text(text: str) -> str:
    """
    Normalise whitespace and remove non-printable characters.

    Steps:
    1. Unicode normalisation (NFC)
    2. Collapse multiple whitespace into a single space
    3. Strip leading/trailing whitespace
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def sanitize_query(query: str) -> str:
    """
    Sanitise a user-supplied query string before passing to LLM or external APIs.

    - Strips leading/trailing whitespace
    - Removes characters that could break prompt injection
    - Limits length to 500 chars (matches Pydantic validation)
    """
    # Remove control characters
    query = re.sub(r"[\x00-\x1f\x7f]", "", query)
    # Normalise whitespace
    query = clean_text(query)
    # Truncate
    return query[:500]


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Generator[str, None, None]:
    """
    Split *text* into token-level chunks with overlap.

    Yields strings. The last chunk may be shorter than *chunk_size*.

    Args:
        text:       Input text to split.
        chunk_size: Maximum tokens per chunk.
        overlap:    Number of tokens to repeat from the previous chunk.
    """
    if not text.strip():
        return

    tokens = _ENCODER.encode(text)
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        yield _ENCODER.decode(chunk_tokens)
        if end == len(tokens):
            break
        start += chunk_size - overlap


def normalize_query_for_cache(query: str) -> str:
    """
    Produce a canonical form of a query for use as a cache key.

    Steps:
    1. Lowercase
    2. Strip punctuation
    3. Collapse whitespace

    This ensures 'Transformer Attention!' and 'transformer attention'
    hit the same cache entry (as per TRD §2.4).
    """
    query = query.lower()
    query = re.sub(r"[^\w\s]", "", query)
    query = re.sub(r"\s+", " ", query).strip()
    return query


def deduplicate_papers(primary: list, secondary: list) -> list:
    """
    Remove from *secondary* any papers whose normalised title already appears
    in *primary*. Uses PaperChunk.dedup_key() for comparison.

    Args:
        primary:   Papers already collected (e.g. from arXiv).
        secondary: Candidate papers to filter (e.g. from Semantic Scholar).

    Returns:
        Subset of *secondary* with no title overlaps against *primary*.
    """
    existing_keys = {p.dedup_key() for p in primary}
    return [p for p in secondary if p.dedup_key() not in existing_keys]
