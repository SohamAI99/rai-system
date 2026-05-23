"""
app/services/qdrant_service.py — Qdrant vector database operations.

Public interface:
    create_collection()                     → None
    upsert_papers(papers)                   → int  (points upserted)
    search(query_text, top_k)              → List[VectorResult]
    paper_exists(paper_id)                 → bool

Collection spec (Backend Schema Document §5):
    Name:     research_papers
    Dims:     1536  (text-embedding-3-small)
    Distance: Cosine
    on_disk:  True  (free-tier memory constraint)

Indexed payload fields:
    paper_id  (keyword) — for deduplication checks
    title     (text)    — for keyword filtering
    source    (keyword) — for source-level filtering
    year      (integer) — for date filtering
"""

import hashlib
import uuid
from typing import List, Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    TextIndexParams,
    TokenizerType,
    VectorParams,
)

from app.config import settings
from app.models import PaperChunk, VectorResult
from app.rag.embeddings import generate_embedding, generate_embeddings_batch
from app.utils.logger import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "research_papers"
VECTOR_SIZE = 1536
UPSERT_BATCH_SIZE = 32   # max points per upsert call


# ── Client factory ─────────────────────────────────────────────────────────────

def _get_client() -> AsyncQdrantClient:
    """Return a new AsyncQdrantClient. Called per-operation (connection pooled internally)."""
    return AsyncQdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        timeout=10,
    )


# ── Helpers ────────────────────────────────────────────────────────────────────

def _point_id(paper_id: str, chunk_index: int) -> str:
    """
    Deterministic UUID for a (paper_id, chunk_index) pair.

    Using MD5 as a fast non-crypto hash; collision risk is negligible for
    the volume of papers in this system.
    """
    key = f"{paper_id}:{chunk_index}"
    return str(uuid.UUID(hashlib.md5(key.encode()).hexdigest()))


# ── Public API ─────────────────────────────────────────────────────────────────

async def create_collection() -> None:
    """
    Ensure the 'research_papers' collection exists in Qdrant.

    Idempotent — safe to call on every startup.
    Creates payload indexes for paper_id, title, source, and year.
    """
    client = _get_client()
    try:
        existing = await client.get_collections()
        names = [c.name for c in existing.collections]

        if COLLECTION_NAME not in names:
            logger.info("Creating Qdrant collection: %s", COLLECTION_NAME)
            await client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE,
                    on_disk=True,
                ),
            )

            # Create payload indexes per schema doc §5
            await client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="paper_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            await client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="source",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            await client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="year",
                field_schema=PayloadSchemaType.INTEGER,
            )
            await client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="title",
                field_schema=TextIndexParams(
                    type="text",
                    tokenizer=TokenizerType.WORD,
                    min_token_len=2,
                    max_token_len=20,
                    lowercase=True,
                ),
            )
            logger.info("Collection '%s' created with payload indexes.", COLLECTION_NAME)
        else:
            logger.info("Collection '%s' already exists — skipping creation.", COLLECTION_NAME)

    except Exception as exc:
        logger.error("Failed to create Qdrant collection: %s", exc)
        raise
    finally:
        await client.close()


async def upsert_papers(papers: List[PaperChunk]) -> int:
    """
    Embed and upsert a list of PaperChunks into Qdrant.

    Uses batch embedding for efficiency. Points are upserted in batches
    of UPSERT_BATCH_SIZE to avoid payload size limits.

    Args:
        papers: PaperChunk list to ingest.

    Returns:
        Number of points successfully upserted.
    """
    if not papers:
        return 0

    client = _get_client()
    total_upserted = 0

    try:
        # Batch embed all chunk_texts in one API call
        texts = [p.chunk_text for p in papers]
        vectors = await generate_embeddings_batch(texts)

        # Build PointStructs
        points: List[PointStruct] = []
        for paper, vector in zip(papers, vectors):
            points.append(
                PointStruct(
                    id=_point_id(paper.paper_id, paper.chunk_index),
                    vector=vector,
                    payload={
                        "paper_id": paper.paper_id,
                        "title": paper.title,
                        "authors": paper.authors,
                        "year": paper.year,
                        "abstract": paper.abstract,
                        "chunk_text": paper.chunk_text,
                        "chunk_index": paper.chunk_index,
                        "source": paper.source,
                        "url": paper.url,
                        "citation_count": paper.citation_count,
                    },
                )
            )

        # Upsert in batches
        for i in range(0, len(points), UPSERT_BATCH_SIZE):
            batch = points[i : i + UPSERT_BATCH_SIZE]
            await client.upsert(
                collection_name=COLLECTION_NAME,
                points=batch,
                wait=True,
            )
            total_upserted += len(batch)
            logger.debug("Upserted batch %d–%d", i, i + len(batch))

        logger.info("Upserted %d points into '%s'.", total_upserted, COLLECTION_NAME)
        return total_upserted

    except Exception as exc:
        logger.error("Qdrant upsert failed: %s", exc)
        raise
    finally:
        await client.close()


async def search(
    query_text: str,
    top_k: int = 20,
    source_filter: Optional[str] = None,
) -> List[VectorResult]:
    """
    Semantic search in Qdrant for the given query text.

    Args:
        query_text:    Query string to embed and search against.
        top_k:         Number of results to retrieve (default 20 for hybrid reranking).
        source_filter: If set ('arxiv' or 'semantic_scholar'), restrict results to that source.

    Returns:
        List[VectorResult] sorted by cosine similarity (descending).
        Returns [] on any Qdrant error.
    """
    if not query_text.strip():
        return []

    client = _get_client()
    try:
        query_vector = await generate_embedding(query_text)

        query_filter = None
        if source_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=source_filter),
                    )
                ]
            )

        hits = await client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=query_filter,
        )

        results: List[VectorResult] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                VectorResult(
                    paper_id=payload.get("paper_id", ""),
                    title=payload.get("title", ""),
                    authors=payload.get("authors", []),
                    year=payload.get("year", 0),
                    abstract=payload.get("abstract", ""),
                    chunk_text=payload.get("chunk_text", ""),
                    chunk_index=payload.get("chunk_index", 0),
                    source=payload.get("source", ""),
                    url=payload.get("url", ""),
                    citation_count=payload.get("citation_count"),
                    semantic_score=float(hit.score),
                )
            )

        logger.info("Qdrant search returned %d results for query.", len(results))
        return results

    except Exception as exc:
        logger.error("Qdrant search failed: %s", exc)
        return []
    finally:
        await client.close()


async def paper_exists(paper_id: str) -> bool:
    """
    Check whether any chunk of *paper_id* already exists in the collection.

    Useful for avoiding re-ingestion of the same paper across sessions.
    """
    client = _get_client()
    try:
        result = await client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[FieldCondition(key="paper_id", match=MatchValue(value=paper_id))]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return len(result[0]) > 0
    except Exception:
        return False
    finally:
        await client.close()
