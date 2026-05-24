"""
app/rag/ingestion.py — PDF text extraction and chunking.

Uses PyMuPDF (fitz) for text extraction.
Falls back to a clear error if the PDF is image-based / scanned.
"""
import os
from typing import List

from app.models import PaperChunk
from app.utils.logger import get_logger
from app.utils.text_utils import chunk_text, clean_text

logger = get_logger(__name__)

MIN_TEXT_LENGTH = 100  # characters — below this we consider the PDF unreadable


async def ingest_pdf(filepath: str, job_id: str) -> List[PaperChunk]:
    """
    Extract text from *filepath* and return as a list of PaperChunks.

    Args:
        filepath:  Absolute path to the temporary PDF file.
        job_id:    Used to build a stable paper_id for this upload.

    Returns:
        List[PaperChunk] — one chunk per 512-token window, 50-token overlap.

    Raises:
        ValueError: if the PDF is unreadable or contains no extractable text.
    """
    try:
        import fitz  # PyMuPDF — optional dep
    except ImportError:
        logger.error("PyMuPDF not installed. Run: pip install pymupdf")
        return []

    filename = os.path.basename(filepath)
    paper_id = f"pdf_{job_id}"

    # ── Open PDF ───────────────────────────────────────────────────────────────
    try:
        doc = fitz.open(filepath)
    except Exception as exc:
        raise ValueError(f"Could not open '{filename}': {exc}") from exc

    # ── Extract text ───────────────────────────────────────────────────────────
    pages_text: List[str] = []
    for page in doc:
        pages_text.append(page.get_text())
    doc.close()

    raw_text = "\n".join(pages_text)
    full_text = clean_text(raw_text)

    if len(full_text.strip()) < MIN_TEXT_LENGTH:
        raise ValueError(
            f"Could not extract text from '{filename}'. "
            "The PDF may be image-based or scanned. Please use a text-based PDF."
        )

    # ── Derive title ───────────────────────────────────────────────────────────
    # Best effort: use the first non-empty line as the title
    first_line = next(
        (line.strip() for line in full_text.splitlines() if len(line.strip()) > 5),
        filename,
    )
    title = first_line[:120]

    # Abstract proxy: first 500 characters of extracted text
    abstract_proxy = full_text[:500].replace("\n", " ").strip()

    # ── Chunk text ─────────────────────────────────────────────────────────────
    chunks: List[str] = list(chunk_text(full_text, chunk_size=512, overlap=50))

    if not chunks:
        raise ValueError(f"Text extracted from '{filename}' could not be chunked.")

    paper_chunks: List[PaperChunk] = []
    for i, chunk in enumerate(chunks):
        paper_chunks.append(
            PaperChunk(
                paper_id=paper_id,
                title=title,
                authors=[],
                year=0,
                abstract=abstract_proxy,
                chunk_text=chunk,
                chunk_index=i,
                source="pdf_upload",
                url=filename,
                citation_count=None,
            )
        )

    logger.info(
        "Ingested PDF '%s': %d chunks from %d chars of text.",
        filename,
        len(paper_chunks),
        len(full_text),
    )
    return paper_chunks
