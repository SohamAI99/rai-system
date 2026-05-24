"""
app/rag/retrieval.py — Hybrid retrieval: semantic (0.7) + BM25 (0.3).
Follows TRD §5.2.
"""
import re
from typing import List, Optional
from rank_bm25 import BM25Okapi
from app.models import PaperChunk, VectorResult
from app.services.qdrant_service import QdrantService, qdrant_service
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, and split into word tokens."""
    return re.sub(r"[^\w\s]", "", text.lower()).split()


def _bm25_scores(query: str, papers: List[PaperChunk]) -> List[float]:
    """
    Compute normalised BM25 scores for each paper against the query.

    Returns a list of floats in [0, 1] in the same order as papers.
    """
    if not papers:
        return []
    corpus = [_tokenize(p.abstract + " " + p.title) for p in papers]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(_tokenize(query))
    max_score = max(scores) if max(scores) > 0 else 1.0
    return [float(s / max_score) for s in scores]


async def hybrid_retrieve(
    query: str,
    papers: List[PaperChunk],
    top_k: int = 20,
    qdrant_svc: Optional[QdrantService] = None,
) -> List[VectorResult]:
    """
    Hybrid semantic + BM25 retrieval.

    Combines Qdrant cosine similarity (weight 0.7) with BM25 keyword
    matching (weight 0.3) and returns the top_k VectorResult objects
    sorted by combined score descending.

    Falls back to pure BM25 ranking when Qdrant is unavailable.
    """
    svc = qdrant_svc or qdrant_service

    # ── Semantic search via Qdrant ──────────────────────────────────────────
    semantic_results = await svc.search(query, top_k=top_k)
    semantic_map: dict[str, VectorResult] = {r.paper_id: r for r in semantic_results}

    # ── BM25 scores on the candidate papers ────────────────────────────────
    bm25_map: dict[str, float] = {}
    if papers:
        bm25_raw = _bm25_scores(query, papers)
        for paper, score in zip(papers, bm25_raw):
            bm25_map[paper.paper_id] = score

    # ── Combine scores ──────────────────────────────────────────────────────
    all_ids = set(semantic_map.keys()) | set(bm25_map.keys())
    combined: List[tuple[float, VectorResult]] = []

    for pid in all_ids:
        sem_score = semantic_map[pid].score if pid in semantic_map else 0.0
        bm25_score = bm25_map.get(pid, 0.0)
        combined_score = 0.7 * sem_score + 0.3 * bm25_score

        if pid in semantic_map:
            result = semantic_map[pid]
        else:
            # BM25-only hit — build VectorResult from the PaperChunk
            paper = next((p for p in papers if p.paper_id == pid), None)
            if not paper:
                continue
            result = VectorResult(
                paper_id=paper.paper_id,
                title=paper.title,
                score=bm25_score,
                abstract=paper.abstract,
                chunk_text=paper.chunk_text,
                chunk_index=paper.chunk_index,
                source=paper.source,
                url=paper.url,
                year=paper.year,
                citation_count=paper.citation_count,
            )

        result = result.model_copy(update={"score": combined_score})
        combined.append((combined_score, result))

    combined.sort(key=lambda x: x[0], reverse=True)
    results = [r for _, r in combined[:top_k]]

    # ── BM25 fallback when Qdrant is unreachable ────────────────────────────
    if not results and papers:
        logger.warning("Qdrant unavailable, falling back to BM25-only retrieval.")
        bm25_raw = _bm25_scores(query, papers)
        scored = sorted(zip(papers, bm25_raw), key=lambda x: x[1], reverse=True)
        results = [
            VectorResult(
                paper_id=p.paper_id,
                title=p.title,
                score=score,
                abstract=p.abstract,
                chunk_text=p.chunk_text,
                chunk_index=p.chunk_index,
                source=p.source,
                url=p.url,
                year=p.year,
                citation_count=p.citation_count,
            )
            for p, score in scored[:top_k]
        ]

    logger.info("Hybrid retrieval returned %d results.", len(results))
    return results
