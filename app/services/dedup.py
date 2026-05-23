"""
app/services/dedup.py — Cross-source paper deduplication.

When arXiv and Semantic Scholar both return the same paper (common for
popular works), we must merge the records instead of sending duplicates
into the embedding pipeline.

Strategy (Implementation Plan Day 3):
    - Normalise titles: lowercase, strip punctuation, collapse whitespace
    - Two papers are duplicates if their normalised titles match exactly
    - On collision: keep the arXiv record and merge Semantic Scholar's
      citation_count into it (since arXiv doesn't provide this)

Public interface:
    deduplicate(papers) → List[PaperChunk]
    merge_results(arxiv_papers, ss_papers) → List[PaperChunk]
"""

import re
from typing import Dict, List

from app.models import PaperChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Normalisation ──────────────────────────────────────────────────────────────

def _normalise_title(title: str) -> str:
    """
    Produce a canonical key from a paper title for equality comparison.

    Steps:
    1. Lowercase
    2. Replace hyphens and en/em dashes with spaces (so 'Pre-training' == 'Pre training')
    3. Remove all remaining punctuation (keeps only word characters and spaces)
    4. Collapse multiple spaces to one
    5. Strip surrounding whitespace
    """
    title = title.lower()
    title = re.sub(r"[-\u2013\u2014]", " ", title)   # hyphens, en-dash, em-dash → space
    title = re.sub(r"[^\w\s]", "", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


# ── Core deduplication ─────────────────────────────────────────────────────────

def deduplicate(papers: List[PaperChunk]) -> List[PaperChunk]:
    """
    Remove duplicates within a single list of PaperChunks.

    For papers with the same normalised title, the first occurrence is kept.
    Order is preserved for the kept records.

    Args:
        papers: Mixed-source list of PaperChunks (may contain duplicates).

    Returns:
        List[PaperChunk] with duplicates removed, original order preserved.
    """
    seen: Dict[str, bool] = {}
    unique: List[PaperChunk] = []

    for paper in papers:
        key = _normalise_title(paper.title)
        if key not in seen:
            seen[key] = True
            unique.append(paper)
        else:
            logger.debug(
                "Dedup: dropping duplicate '%s' (source=%s)",
                paper.title[:60],
                paper.source,
            )

    removed = len(papers) - len(unique)
    if removed:
        logger.info("Dedup: removed %d duplicate paper(s) from combined list.", removed)

    return unique


def merge_results(
    arxiv_papers: List[PaperChunk],
    ss_papers: List[PaperChunk],
) -> List[PaperChunk]:
    """
    Merge arXiv and Semantic Scholar results, deduplicating by title.

    Merge strategy:
    - Build a lookup of normalised arXiv titles → PaperChunk
    - For each SS paper:
        - If no arXiv match: add it to the result list (novel SS paper)
        - If arXiv match found: enrich the arXiv record's citation_count
          from the SS record (arXiv doesn't provide citation counts)
    - arXiv papers appear first (preserving their ranking); novel SS
      papers are appended after.

    Args:
        arxiv_papers: Results from search_arxiv().
        ss_papers:    Results from search_semantic_scholar().

    Returns:
        Merged, deduplicated List[PaperChunk].
    """
    # Index arXiv papers by normalised title for O(1) lookup
    arxiv_index: Dict[str, PaperChunk] = {
        _normalise_title(p.title): p for p in arxiv_papers
    }

    novel_ss: List[PaperChunk] = []
    enriched = 0

    for ss_paper in ss_papers:
        key = _normalise_title(ss_paper.title)

        if key in arxiv_index:
            # Enrich arXiv record with citation count from SS
            arXiv_paper = arxiv_index[key]
            if arXiv_paper.citation_count is None and ss_paper.citation_count is not None:
                # PaperChunk is a Pydantic model — use model_copy to produce updated instance
                arxiv_index[key] = arXiv_paper.model_copy(
                    update={"citation_count": ss_paper.citation_count}
                )
                enriched += 1
                logger.debug(
                    "Enriched '%s' with citation_count=%d from Semantic Scholar.",
                    ss_paper.title[:60],
                    ss_paper.citation_count,
                )
        else:
            novel_ss.append(ss_paper)

    if enriched:
        logger.info(
            "Merge: enriched %d arXiv paper(s) with citation counts from SS.",
            enriched,
        )
    if novel_ss:
        logger.info(
            "Merge: added %d novel Semantic Scholar paper(s) not in arXiv results.",
            len(novel_ss),
        )

    # arXiv papers (now enriched) first, then novel SS papers
    merged = list(arxiv_index.values()) + novel_ss

    logger.info(
        "Merge complete: %d arXiv + %d SS → %d unique papers after dedup.",
        len(arxiv_papers),
        len(ss_papers),
        len(merged),
    )

    return merged
