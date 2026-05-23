"""
app/rag/retrieval.py — Hybrid retrieval combining semantic + BM25 scores.

Public interface:
    hybrid_retrieve(query, papers, top_k) → List[VectorResult]

Algorithm (TRD §5.2):
    1. Upsert `papers` into Qdrant (skipped if already present)
    2. Semantic search → top 20 candidates with cosine similarity scores
    3. BM25 on the returned candidates' chunk_text → keyword scores
    4. Normalise both score sets to [0, 1]
    5. Combine: hybrid = 0.7 * semantic + 0.3 * bm25
    6. Sort by hybrid score descending, return top_k

If Qdrant returns no results (empty collection / service down), falls back
to BM25-only ranking over the input `papers` list.
"""

from typing import List

from rank_bm25 import BM25Okapi

from app.models import PaperChunk, VectorResult
from app.services.qdrant_service import search as qdrant_search, upsert_papers
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Weights from TRD §5.2
SEMANTIC_WEIGHT = 0.7
BM25_WEIGHT = 0.3


# ── BM25 helpers ───────────────────────────────────────────────────────────────

def _tokenize(text: str) -> List[str]:
    """Simple whitespace + lowercase tokeniser for BM25."""
    return text.lower().split()


def _bm25_scores(query: str, corpus_texts: List[str]) -> List[float]:
    """
    Compute BM25 scores for each text in *corpus_texts* against *query*.

    Returns normalised scores in [0, 1]. If all scores are 0, returns zeros.
    """
    tokenized_corpus = [_tokenize(t) for t in corpus_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    raw_scores = bm25.get_scores(_tokenize(query))

    max_score = max(raw_scores) if len(raw_scores) > 0 else 0.0
    if max_score == 0.0:
        return [0.0] * len(corpus_texts)
    return [float(s / max_score) for s in raw_scores]


def _normalize_scores(scores: List[float]) -> List[float]:
    """Min-max normalise a list of floats to [0, 1]."""
    if not scores:
        return []
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return [1.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]


# ── Fallback: BM25-only over PaperChunk list ──────────────────────────────────

def _bm25_only_rank(
    query: str, papers: List[PaperChunk], top_k: int
) -> List[VectorResult]:
    """
    Rank *papers* purely by BM25 when Qdrant is unavailable.

    Used as a graceful fallback so the pipeline never returns empty results
    just because the vector DB is down.
    """
    if not papers:
        return []

    texts = [p.chunk_text for p in papers]
    scores = _bm25_scores(query, texts)

    results = []
    for paper, bm25_score in zip(papers, scores):
        vr = VectorResult.from_paper_chunk(paper)
        vr.bm25_score = bm25_score
        vr.hybrid_score = bm25_score   # no semantic score available
        results.append(vr)

    results.sort(key=lambda r: r.hybrid_score, reverse=True)
    logger.info("BM25-only fallback returned %d results.", len(results[:top_k]))
    return results[:top_k]


# ── Public API ─────────────────────────────────────────────────────────────────

async def hybrid_retrieve(
    query: str,
    papers: List[PaperChunk],
    top_k: int = 5,
) -> List[VectorResult]:
    """
    Perform hybrid retrieval: semantic (Qdrant) + keyword (BM25).

    Args:
        query:   User's original research query.
        papers:  Papers fetched from arXiv / Semantic Scholar — they are
                 upserted into Qdrant first so the semantic search has data.
        top_k:   Final number of results to return after reranking.

    Returns:
        List[VectorResult] sorted by hybrid_score descending.
    """
    if not papers:
        logger.warning("hybrid_retrieve called with empty papers list.")
        return []

    # Step 1 — Ingest papers into Qdrant
    try:
        n_upserted = await upsert_papers(papers)
        logger.info("Upserted %d papers before hybrid search.", n_upserted)
    except Exception as exc:
        logger.error("Upsert failed — falling back to BM25-only: %s", exc)
        return _bm25_only_rank(query, papers, top_k)

    # Step 2 — Semantic search: fetch top 20 candidates
    semantic_results = await qdrant_search(query_text=query, top_k=20)

    if not semantic_results:
        logger.warning("Qdrant returned no results — falling back to BM25-only.")
        return _bm25_only_rank(query, papers, top_k)

    # Step 3 — BM25 on the Qdrant candidates
    corpus_texts = [r.chunk_text for r in semantic_results]
    bm25_raw = _bm25_scores(query, corpus_texts)

    # Step 4 — Normalise semantic scores
    sem_raw = [r.semantic_score for r in semantic_results]
    sem_norm = _normalize_scores(sem_raw)

    # Step 5 — Combine and attach scores
    for result, sem, bm25 in zip(semantic_results, sem_norm, bm25_raw):
        result.bm25_score = bm25
        result.hybrid_score = round(
            SEMANTIC_WEIGHT * sem + BM25_WEIGHT * bm25, 6
        )

    # Step 6 — Sort by hybrid score, return top_k
    semantic_results.sort(key=lambda r: r.hybrid_score, reverse=True)
    final = semantic_results[:top_k]

    logger.info(
        "hybrid_retrieve → top %d | scores: %s",
        len(final),
        [round(r.hybrid_score, 3) for r in final],
    )
    return final
