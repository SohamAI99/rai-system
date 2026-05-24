"""
app/services/qdrant_service.py — Qdrant vector database operations.
Collection: research_papers, 1536 dims, Cosine distance.
"""
from typing import List, Optional
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition,
    MatchValue, PayloadSchemaType,
)
from app.models import PaperChunk, VectorResult
from app.rag.embeddings import generate_embedding
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
COLLECTION_NAME = "research_papers"
VECTOR_SIZE = 1536


class QdrantService:
    """Manages all interactions with the Qdrant vector database."""

    def __init__(self):
        self._client: AsyncQdrantClient | None = None

    def _get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            self._client = AsyncQdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                timeout=10.0,
            )
        return self._client

    async def create_collection_if_not_exists(self) -> None:
        """Create the research_papers collection in Qdrant if it does not exist."""
        try:
            client = self._get_client()
            existing = await client.get_collections()
            names = [c.name for c in existing.collections]
            if COLLECTION_NAME not in names:
                await client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=VECTOR_SIZE,
                        distance=Distance.COSINE,
                        on_disk=True,
                    ),
                )
                # Create payload indexes for fast filtering
                await client.create_payload_index(
                    COLLECTION_NAME, "paper_id", PayloadSchemaType.KEYWORD
                )
                await client.create_payload_index(
                    COLLECTION_NAME, "title", PayloadSchemaType.TEXT
                )
                await client.create_payload_index(
                    COLLECTION_NAME, "source", PayloadSchemaType.KEYWORD
                )
                await client.create_payload_index(
                    COLLECTION_NAME, "year", PayloadSchemaType.INTEGER
                )
                logger.info("Created Qdrant collection '%s'", COLLECTION_NAME)
            else:
                logger.info("Qdrant collection '%s' already exists.", COLLECTION_NAME)
        except Exception as exc:
            logger.warning("Could not create Qdrant collection: %s", exc)

    async def upsert_papers(self, papers: List[PaperChunk]) -> int:
        """
        Embed and upsert a list of PaperChunk objects into Qdrant.

        Returns the number of points successfully upserted.
        """
        if not papers:
            return 0
        try:
            client = self._get_client()
            await self.create_collection_if_not_exists()
            points = []
            for paper in papers:
                vec = await generate_embedding(paper.chunk_text)
                # Deterministic integer ID from paper_id + chunk_index
                point_id = abs(hash(f"{paper.paper_id}_{paper.chunk_index}")) % (2**63)
                payload = {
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
                }
                points.append(PointStruct(id=point_id, vector=vec, payload=payload))
            await client.upsert(
                collection_name=COLLECTION_NAME, points=points, wait=True
            )
            logger.info("Upserted %d points into Qdrant.", len(points))
            return len(points)
        except Exception as exc:
            logger.error("Qdrant upsert failed: %s", exc)
            return 0

    async def search(
        self,
        query_text: str,
        top_k: int = 20,
        filter_source: str | None = None,
    ) -> List[VectorResult]:
        """
        Semantic search in Qdrant using cosine similarity.

        Returns up to top_k VectorResult objects, empty list on failure.
        """
        try:
            client = self._get_client()
            query_vec = await generate_embedding(query_text)
            search_filter = None
            if filter_source:
                search_filter = Filter(
                    must=[
                        FieldCondition(
                            key="source", match=MatchValue(value=filter_source)
                        )
                    ]
                )
            results = await client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vec,
                limit=top_k,
                query_filter=search_filter,
                with_payload=True,
            )
            out = []
            for r in results:
                p = r.payload or {}
                out.append(
                    VectorResult(
                        paper_id=p.get("paper_id", ""),
                        title=p.get("title", ""),
                        score=float(r.score),
                        abstract=p.get("abstract", ""),
                        chunk_text=p.get("chunk_text", ""),
                        chunk_index=p.get("chunk_index", 0),
                        source=p.get("source", ""),
                        url=p.get("url", ""),
                        year=int(p.get("year") or 0),
                        citation_count=p.get("citation_count"),
                    )
                )
            return out
        except Exception as exc:
            logger.warning("Qdrant search failed: %s", exc)
            return []

    async def paper_exists(self, paper_id: str) -> bool:
        """Check whether any chunks for a given paper_id exist in Qdrant."""
        try:
            client = self._get_client()
            results = await client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="paper_id", match=MatchValue(value=paper_id)
                        )
                    ]
                ),
                limit=1,
            )
            return len(results[0]) > 0
        except Exception:
            return False


# Module-level singleton
qdrant_service = QdrantService()
