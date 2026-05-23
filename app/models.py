"""
app/models.py — Shared internal data models.

These are NOT API request/response schemas (those live in app/api/schemas/).
These are the core domain objects that flow through the agent pipeline:

    PaperChunk     — a single paper (or chunk of one) from any source
    VectorResult   — a Qdrant search hit enriched with hybrid score
    AnalysisOutput — structured extraction produced by the analysis agent

Field names and types match Backend Schema Document §4 exactly.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class PaperChunk(BaseModel):
    """
    Represents one paper (or a text chunk of one) retrieved from any source.

    For Day 2 (arXiv) and Day 3 (Semantic Scholar) the full abstract is stored
    as both `abstract` and `chunk_text` with `chunk_index = 0`.
    True token-level chunking happens in Day 4 during Qdrant ingestion.
    """

    paper_id: str = Field(
        description="arXiv ID (e.g. '2301.00001') or Semantic Scholar corpusId."
    )
    title: str = Field(description="Full paper title.")
    authors: List[str] = Field(description="List of author full names.")
    year: int = Field(description="Four-digit publication year.")
    abstract: str = Field(description="Full abstract text as returned by the source API.")
    chunk_text: str = Field(
        description=(
            "Text content of this specific chunk. "
            "Equal to abstract for single-chunk papers; "
            "a token-level slice for multi-chunk ingested PDFs."
        )
    )
    chunk_index: int = Field(
        default=0,
        description="Zero-based position of this chunk within the paper.",
    )
    source: str = Field(
        description="Origin of this record: 'arxiv' or 'semantic_scholar'.",
    )
    url: str = Field(description="Canonical URL linking directly to the paper.")
    citation_count: Optional[int] = Field(
        default=None,
        description="Number of citations — populated by Semantic Scholar only.",
    )

    def dedup_key(self) -> str:
        """
        Returns a normalised title string used for cross-source deduplication.

        Lowercased, whitespace-collapsed so 'Attention Is All You Need' and
        'attention is all you need' hash to the same key.
        """
        import re
        return re.sub(r"\s+", " ", self.title.lower().strip())


class AnalysisOutput(BaseModel):
    """
    Structured extraction produced by the GPT-4o analysis agent (Day 10).

    Field names and types match Backend Schema Document §4.2 exactly.
    """

    methodology: str = Field(
        description="Techniques, architectures, and approaches used in the paper(s)."
    )
    key_findings: List[str] = Field(
        description="Main results and contributions — 3 to 7 bullet points.",
        min_length=1,
    )
    limitations: List[str] = Field(
        description="Stated weaknesses, constraints, or caveats from the papers.",
        default_factory=list,
    )
    research_gaps: List[str] = Field(
        description="Open problems and areas not addressed — future work directions.",
        default_factory=list,
    )
    benchmarks: List[str] = Field(
        description="Datasets, evaluation metrics, and benchmarks mentioned.",
        default_factory=list,
    )
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="LLM self-assessed confidence in the extraction (0.0–1.0).",
    )


class VectorResult(BaseModel):
    """
    A retrieval hit from Qdrant, enriched with hybrid scoring.

    Starts as a pure semantic search result; retrieval.py adds bm25_score
    and hybrid_score; reranker.py optionally updates rerank_score.
    The `score` field always holds the final ranking score used downstream.
    """

    paper_id: str
    title: str
    authors: List[str] = Field(default_factory=list)
    year: int = 0
    abstract: str = ""
    chunk_text: str = ""
    chunk_index: int = 0
    source: str = ""
    url: str = ""
    citation_count: Optional[int] = None

    # Scoring fields — populated progressively by the retrieval pipeline
    semantic_score: float = Field(
        default=0.0, description="Raw cosine similarity from Qdrant (0-1)."
    )
    bm25_score: float = Field(
        default=0.0, description="Normalised BM25 keyword relevance score (0-1)."
    )
    hybrid_score: float = Field(
        default=0.0,
        description="Combined score: 0.7 * semantic + 0.3 * bm25.",
    )
    rerank_score: Optional[float] = Field(
        default=None,
        description="Cross-encoder logit; set by reranker.py when available.",
    )

    @property
    def score(self) -> float:
        """Best available score for ranking: rerank > hybrid > semantic."""
        if self.rerank_score is not None:
            return self.rerank_score
        if self.hybrid_score > 0:
            return self.hybrid_score
        return self.semantic_score

    @classmethod
    def from_paper_chunk(cls, paper: "PaperChunk", semantic_score: float = 0.0) -> "VectorResult":
        """Convenience constructor when converting a PaperChunk into a VectorResult."""
        return cls(
            paper_id=paper.paper_id,
            title=paper.title,
            authors=paper.authors,
            year=paper.year,
            abstract=paper.abstract,
            chunk_text=paper.chunk_text,
            chunk_index=paper.chunk_index,
            source=paper.source,
            url=paper.url,
            citation_count=paper.citation_count,
            semantic_score=semantic_score,
        )
